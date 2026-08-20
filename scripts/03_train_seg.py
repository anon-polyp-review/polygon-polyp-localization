"""
03_train_seg.py
================
Trains YOLOv8n-seg on all 5 folds. Hyperparameters below match the most
deliberate/"final" training run in the original notebooks (the
Publication_Run/phase1_train.py cell), not the earlier ad-hoc
baseline/augmented/medium/small experiments that produced inconsistent
numbers. Pick ONE config and use it for every reported number in the paper.

Usage:
    python 03_train_seg.py --kfold_dir /path/to/kvasir/kfold_data_seg \
        --save_dir /path/to/Publication_Run/seg_baseline --epochs 250 --imgsz 800
"""
import argparse
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")


# Defaults match your notebook's Kvasir-SEG layout.
KVASIR_ROOT = r".\kvasir_dataset"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kfold_dir", default=os.path.join(KVASIR_ROOT, "kfold_data_seg"))
    ap.add_argument("--save_dir", default=os.path.join(KVASIR_ROOT, "Publication_Run", "kvasir_seg"))
    ap.add_argument("--model", default="yolov8n-seg.pt")
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    from ultralytics import YOLO  # import after setting CUDA_VISIBLE_DEVICES
    import torch

    print(f"GPU  : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"Save : {args.save_dir}")

    Path(args.save_dir).mkdir(parents=True, exist_ok=True)

    for fold in range(1, args.n_folds + 1):
        print(f"\n{'=' * 50}\n  FOLD {fold}/{args.n_folds}\n{'=' * 50}")
        model = YOLO(args.model)  # fresh pretrained weights every fold
        model.train(
            data=os.path.join(args.kfold_dir, f"data_fold_{fold}.yaml"),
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
            copy_paste_mode="flip",
            perspective=0.0005,
            cache=True,
            deterministic=True,
            project=args.save_dir,
            name=f"fold_{fold}",
            exist_ok=True,
            verbose=True,
        )
        print(f"  Fold {fold} complete -> {args.save_dir}/fold_{fold}/weights/best.pt")

    print(f"\nAll {args.n_folds} folds done. Run 04_evaluate.py next.")


if __name__ == "__main__":
    main()


