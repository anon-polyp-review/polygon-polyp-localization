"""
08_significance_extra.py
==========================
Adds a Wilcoxon signed-rank test (nonparametric, doesn't assume normality
of the 5 fold-level differences the way the paired t-test does) alongside
the existing paired t-test, as a robustness check for Table 7. Reuses the
per_fold_means.csv already written by 04_evaluate.py -- no re-evaluation,
no retraining.

Usage:
    python 08_significance_extra.py
"""
import argparse
import os
from pathlib import Path

import pandas as pd
from scipy import stats

KVASIR_ROOT = r".\kvasir_dataset"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_fold_means_csv", default=os.path.join(
        KVASIR_ROOT, "Publication_Run", "kvasir_results", "per_fold_means.csv"))
    ap.add_argument("--out_csv", default=os.path.join(
        KVASIR_ROOT, "Publication_Run", "kvasir_results", "significance_full.csv"))
    args = ap.parse_args()

    df = pd.read_csv(args.per_fold_means_csv)
    print(f"Loaded {len(df)} fold-level rows from {args.per_fold_means_csv}")
    print(df)

    rows = []
    comparisons = []
    if "bbox_iou" in df.columns:
        comparisons.append(("Polygon vs BBox (IoU)", df["poly_iou"], df["bbox_iou"]))
    if "seg_iou" in df.columns:
        comparisons.append(("Polygon vs Seg (IoU)", df["poly_iou"], df["seg_iou"]))

    for label, a, b in comparisons:
        t_stat, t_p = stats.ttest_rel(a, b)
        try:
            w_stat, w_p = stats.wilcoxon(a, b)
        except ValueError as e:
            # Wilcoxon needs n>=6 for the normal approximation by default in
            # some scipy versions and can fail outright on n=5 with all-same-
            # sign differences; report NaN rather than crash.
            w_stat, w_p = float("nan"), float("nan")
            print(f"  [WARN] Wilcoxon failed for {label}: {e}")

        rows.append({
            "comparison": label,
            "n_folds": len(a),
            "mean_diff": float((a - b).mean()),
            "paired_ttest_t": t_stat,
            "paired_ttest_p": t_p,
            "wilcoxon_stat": w_stat,
            "wilcoxon_p": w_p,
        })

    out_df = pd.DataFrame(rows)
    print("\n" + "=" * 70)
    print("SIGNIFICANCE SUMMARY (paired t-test + Wilcoxon signed-rank)")
    print("=" * 70)
    print(out_df.to_string(index=False))

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)
    print(f"\nSaved -> {args.out_csv}")
    print("\nNOTE: n=5 is small for both tests. Report both; if they agree, that's")
    print("your strongest evidence. If they disagree, say so explicitly in the paper")
    print("rather than picking whichever test supports the claim you want.")


if __name__ == "__main__":
    main()


