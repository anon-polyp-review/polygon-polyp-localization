r"""
04_aggregate_seeds.py
=======================
Aggregates results across multiple fixed-split seed runs (each produced by
01_make_fixed_split.py -> 02_train_fixed.py -> 03_evaluate_fixed.py with a
different --seed) to answer the actual question that motivates running
multiple seeds: is the strong single-seed result (e.g. seg IoU ~0.84,
matching PraNet) a real, reproducible property of a 900/100-style split, or
did that particular random test set happen to be easier than average?

With per-image std around 0.20 on a 100-image test set, the standard error
of the mean is ~0.02 -- comparable in magnitude to the ~0.03 gap you saw
between the 5-fold result (0.807) and the single seed=42 fixed-split result
(0.838). Only multiple independent seeds can distinguish "real effect from
more training data" from "one lucky test set."

Usage (after running seeds 42, 1, 2 through the full 01->02->03 pipeline,
each into its own --out_dir):
    python 04_aggregate_seeds.py --results_dirs ".\fixedsplit_experiment\kvasir_seed42\results" ".\fixedsplit_experiment\kvasir_seed1\results" ".\fixedsplit_experiment\kvasir_seed2\results" --out_csv ".\fixedsplit_experiment\kvasir_seed_aggregate.csv"
"""
import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dirs", nargs="+", required=True,
                     help="two or more --out_dir paths from 03_evaluate_fixed.py runs, one per seed")
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    seed_means = []
    for rd in args.results_dirs:
        summary_path = Path(rd) / "summary_fixedsplit.csv"
        if not summary_path.exists():
            print(f"[WARN] missing {summary_path} -- skipping this seed")
            continue
        summary = pd.read_csv(summary_path).set_index("metric")["mean"]
        seed_means.append({
            "run_dir": str(rd),
            "seg_iou": summary["seg_iou"], "poly_iou": summary["poly_iou"], "bbox_iou": summary["bbox_iou"],
            "seg_dice": summary["seg_dice"], "poly_dice": summary["poly_dice"], "bbox_dice": summary["bbox_dice"],
        })
        print(f"  loaded {rd}: seg_iou={summary['seg_iou']:.4f}  poly_iou={summary['poly_iou']:.4f}  "
              f"bbox_iou={summary['bbox_iou']:.4f}")

    if len(seed_means) < 2:
        raise ValueError("Need at least 2 completed seed runs to aggregate. Run more seeds first.")

    seed_df = pd.DataFrame(seed_means)
    print(f"\n{'=' * 70}\nPER-SEED RESULTS ({len(seed_df)} seeds)\n{'=' * 70}")
    print(seed_df.to_string(index=False))

    metrics = ["seg_iou", "poly_iou", "bbox_iou", "seg_dice", "poly_dice", "bbox_dice"]
    agg = pd.DataFrame({
        "metric": metrics,
        "mean_across_seeds": [seed_df[m].mean() for m in metrics],
        "std_across_seeds": [seed_df[m].std(ddof=1) for m in metrics],
        "min": [seed_df[m].min() for m in metrics],
        "max": [seed_df[m].max() for m in metrics],
    })
    print(f"\n{'=' * 70}\nCROSS-SEED SUMMARY (mean +/- std ACROSS seeds -- this is the number to trust)\n{'=' * 70}")
    print(agg.to_string(index=False))

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    agg.to_csv(args.out_csv, index=False)
    seed_df.to_csv(Path(args.out_csv).parent / (Path(args.out_csv).stem + "_per_seed.csv"), index=False)

    seg_std = agg.loc[agg["metric"] == "seg_iou", "std_across_seeds"].values[0]
    print(f"\n{'-' * 70}")
    if seg_std < 0.01:
        print(f"seg_iou std across seeds = {seg_std:.4f} -- TIGHT. The single-seed result looks reproducible,")
        print("not a lucky draw. Reasonable to report the cross-seed mean +/- std in the paper.")
    else:
        print(f"seg_iou std across seeds = {seg_std:.4f} -- NOTABLE spread. Individual seeds (including the")
        print("original seed=42 run) should NOT be reported alone -- use the cross-seed mean +/- std instead,")
        print("and disclose this spread explicitly if these results are used in the paper.")
    print(f"\nSaved -> {args.out_csv}")


if __name__ == "__main__":
    main()


