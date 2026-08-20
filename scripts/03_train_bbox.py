"""
03_train_bbox.py
=================
Trains the YOLOv8n DETECTION model on the same 5 folds -- this is the
"BBox (Baseline 1)" row in Table 1. Uses matching hyperparameters to
03_train_seg.py wherever they overlap, so the bbox-vs-polygon comparison
isn't confounded by different training recipes (the original notebooks
trained bbox with defaults and seg with a heavily tuned recipe, which
inflates the apparent polygon advantage).

Usage:
    python 03_train_bbox.py --kfold_dir /path/to/kvasir/kfold_data_bbox \
        --save_dir /path/to/Publication_Run/bbox_baseline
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
    ap.add_argument("--kfold_dir", default=os.path.join(KVASIR_ROOT, "kfold_data_bbox"))
    ap.add_argument("--save_dir", default=os.path.join(KVASIR_ROOT, "Publication_Run", "kvasir_bbox"))
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    from ultralytics import YOLO
    import torch

    print(f"GPU  : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)

    for fold in range(1, args.n_folds + 1):
        print(f"\n{'=' * 50}\n  FOLD {fold}/{args.n_folds}\n{'=' * 50}")
        model = YOLO(args.model)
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


