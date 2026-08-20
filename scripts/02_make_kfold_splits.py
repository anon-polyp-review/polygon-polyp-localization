"""
02_make_kfold_splits.py
========================
Build stratified-by-index 5-fold train/val splits (800/200 for a
1000-image dataset) and copy images + matching labels into
YOLO's expected  <fold>/images/{train,val}  and  <fold>/labels/{train,val}
layout, then write a data_fold_i.yaml for each fold.

Usage:
    python 02_make_kfold_splits.py \
        --images_dir /path/to/kvasir/images \
        --labels_dir /path/to/kvasir/segmentation_labels \
        --out_dir    /path/to/kvasir/kfold_data_seg \
        --n_splits 5 --seed 42
"""
import argparse
import shutil
from pathlib import Path

from sklearn.model_selection import KFold
from tqdm import tqdm

# Defaults match your notebook's Kvasir-SEG layout.
KVASIR_ROOT = Path(r".\kvasir_dataset")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", default=str(KVASIR_ROOT / "images"))
    ap.add_argument("--label_type", choices=["seg", "bbox"], default="seg",
                     help="seg -> uses segmentation_labels/, writes kfold_data_seg/. "
                          "bbox -> uses bbox_labels/, writes kfold_data_bbox/. "
                          "Run this script twice, once with each value, to build both.")
    ap.add_argument("--labels_dir", default=None, help="override auto-picked labels dir")
    ap.add_argument("--out_dir", default=None, help="override auto-picked output dir")
    ap.add_argument("--n_splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.labels_dir is None:
        args.labels_dir = str(KVASIR_ROOT / ("segmentation_labels" if args.label_type == "seg" else "bbox_labels"))
    if args.out_dir is None:
        args.out_dir = str(KVASIR_ROOT / ("kfold_data_seg" if args.label_type == "seg" else "kfold_data_bbox"))
    print(f"label_type={args.label_type}  labels_dir={args.labels_dir}  out_dir={args.out_dir}")

    images = sorted(
        f for f in Path(args.images_dir).glob("*") if f.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    print(f"Found {len(images)} images")

    kf = KFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(images), start=1):
        print(f"\n{'=' * 30}\nFold {fold_idx}\n{'=' * 30}")
        fold_dir = out_root / f"fold_{fold_idx}"
        for split_name, idxs in (("train", train_idx), ("val", val_idx)):
            img_out = fold_dir / "images" / split_name
            lbl_out = fold_dir / "labels" / split_name
            img_out.mkdir(parents=True, exist_ok=True)
            lbl_out.mkdir(parents=True, exist_ok=True)

            n_missing_label = 0
            for i in tqdm(idxs, desc=f"  {split_name}"):
                img_path = images[i]
                shutil.copy(img_path, img_out / img_path.name)
                lbl_path = Path(args.labels_dir) / f"{img_path.stem}.txt"
                if lbl_path.exists():
                    shutil.copy(lbl_path, lbl_out / lbl_path.name)
                else:
                    n_missing_label += 1
            print(f"  {split_name}: {len(idxs)} images, {n_missing_label} missing labels")

        yaml_path = out_root / f"data_fold_{fold_idx}.yaml"
        yaml_text = (
            f"path: {fold_dir.resolve()}\n"
            f"train: images/train\n"
            f"val: images/val\n"
            f"names:\n"
            f"  0: polyp\n"
        )
        yaml_path.write_text(yaml_text)
        print(f"  wrote {yaml_path}")

    print(f"\nAll {args.n_splits} folds created under {out_root}")


if __name__ == "__main__":
    main()


