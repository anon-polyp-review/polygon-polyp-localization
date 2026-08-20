r"""
01_make_fixed_split.py
========================
Builds a SINGLE, fixed train/test split (not 5-fold) matching the sizes
used by the published segmentation literature's "PraNet protocol"
(900/100 for Kvasir-SEG, 550/62 for CVC-ClinicDB), so our method can be
compared against PraNet/SANet/UACANet/Polyp-PVT/SSFormer under a matching
protocol rather than the 5-fold CV used elsewhere in this project.

IMPORTANT CAVEAT (disclose this in the paper if these results are used):
PraNet's own exact train/test image list is distributed only as a
pre-packaged Google Drive download, not a documented algorithm or a
filename list. This script instead does a FIXED-SEED RANDOM split of the
same SIZES (not verified to be pixel-identical to PraNet's own held-out
images). This matches how several follow-up papers describe their own
"PraNet protocol" splits (e.g. "randomly divided" rather than literally
reusing PraNet's own package), and is the more practical, fully
reproducible choice -- but it is not a guarantee of exact overlap with any
specific paper's held-out test images.

Dataset-agnostic: works for both Kvasir-SEG and CVC-ClinicDB via CLI args.

Usage (Kvasir-SEG, 900/100):
    python 01_make_fixed_split.py \
        --images_dir ".\kvasir_dataset\images" \
        --masks_dir ".\kvasir_dataset\masks" \
        --bbox_labels_dir ".\kvasir_dataset\bbox_labels" \
        --seg_labels_dir ".\kvasir_dataset\segmentation_labels" \
        --n_train 900 --n_test 100 --seed 42 \
        --out_dir ".\fixedsplit_experiment\kvasir\split_data"

Usage (CVC-ClinicDB, 550/62):
    python 01_make_fixed_split.py \
        --images_dir ".\cvc_dataset\images" \
        --masks_dir ".\cvc_dataset\masks" \
        --bbox_labels_dir ".\cvc_dataset\bbox_labels" \
        --seg_labels_dir ".\cvc_dataset\segmentation_labels" \
        --n_train 550 --n_test 62 --seed 42 \
        --out_dir ".\fixedsplit_experiment\cvc\split_data"
"""
import argparse
import random
import shutil
from pathlib import Path


def build_split(images_dir, labels_dir, out_dir, split_name, train_names, test_names, label_tag):
    for split, names in (("train", train_names), ("test", test_names)):
        img_out = Path(out_dir) / label_tag / "images" / split
        lbl_out = Path(out_dir) / label_tag / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        n_missing = 0
        for name in names:
            img_path = Path(images_dir) / name
            shutil.copy(img_path, img_out / name)
            lbl_path = Path(labels_dir) / f"{Path(name).stem}.txt"
            if lbl_path.exists():
                shutil.copy(lbl_path, lbl_out / lbl_path.name)
            else:
                n_missing += 1
        print(f"  [{label_tag}] {split}: {len(names)} images, {n_missing} missing labels")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--masks_dir", required=True, help="not copied, just used to sanity-check every image has a mask")
    ap.add_argument("--bbox_labels_dir", required=True)
    ap.add_argument("--seg_labels_dir", required=True)
    ap.add_argument("--n_train", type=int, required=True)
    ap.add_argument("--n_test", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    images = sorted(
        f.name for f in Path(args.images_dir).glob("*") if f.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    masks_dir = Path(args.masks_dir)
    images = [n for n in images if (masks_dir / n).exists() or (masks_dir / f"{Path(n).stem}.png").exists()]
    print(f"Found {len(images)} images with matching masks in {args.images_dir}")

    total_needed = args.n_train + args.n_test
    if total_needed > len(images):
        raise ValueError(
            f"--n_train + --n_test = {total_needed} exceeds available images ({len(images)}). "
            f"Reduce n_train/n_test or check --images_dir."
        )

    rng = random.Random(args.seed)
    shuffled = images.copy()
    rng.shuffle(shuffled)
    train_names = shuffled[:args.n_train]
    test_names = shuffled[args.n_train:args.n_train + args.n_test]
    # remainder (if len(images) > n_train + n_test) is unused, matching PraNet-protocol
    # style datasets where not every image is necessarily used (rare, but handled here)

    print(f"Fixed split (seed={args.seed}): {len(train_names)} train / {len(test_names)} test "
          f"(unused: {len(images) - total_needed})")

    build_split(args.images_dir, args.bbox_labels_dir, args.out_dir, "bbox", train_names, test_names, "bbox")
    build_split(args.images_dir, args.seg_labels_dir, args.out_dir, "seg", train_names, test_names, "seg")

    # write data.yaml for both bbox and seg
    for tag in ("bbox", "seg"):
        yaml_path = Path(args.out_dir) / f"data_{tag}.yaml"
        fold_dir = Path(args.out_dir) / tag
        yaml_path.write_text(
            f"path: {fold_dir.resolve()}\n"
            f"train: images/train\n"
            f"val: images/test\n"
            f"names:\n"
            f"  0: polyp\n"
        )
        print(f"  wrote {yaml_path}")

    # also save the exact filename lists, so the split is fully auditable/reproducible
    (Path(args.out_dir) / "train_images.txt").write_text("\n".join(train_names))
    (Path(args.out_dir) / "test_images.txt").write_text("\n".join(test_names))
    print(f"\nSaved train_images.txt / test_images.txt (auditable exact split) -> {args.out_dir}")
    print("Done. Train with 02_train_fixed.py next.")


if __name__ == "__main__":
    main()


