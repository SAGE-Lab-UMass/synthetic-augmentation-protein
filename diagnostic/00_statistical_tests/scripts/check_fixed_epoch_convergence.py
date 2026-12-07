#!/usr/bin/env python3
"""Scan every run's pretrain_history.csv to check whether fixed-epoch training
is actually stopping near each run's peak val_auc, or well past it (overfitting
into a decayed tail). Reports, per runs-root: how many runs peaked well before
the final epoch, and the average gap between peak and final val_auc.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def scan(runs_root: Path, unit_name: str) -> pd.DataFrame:
    rows = []
    for hist_path in runs_root.glob("*/*/val_*/pretrain_history.csv"):
        arm, unit, fold_dir = hist_path.parts[-4], hist_path.parts[-3], hist_path.parts[-2]
        df = pd.read_csv(hist_path)
        if df.empty:
            continue
        peak_idx = df["val_auc"].idxmax()
        peak_epoch = int(df.loc[peak_idx, "epoch"])
        peak_val = float(df.loc[peak_idx, "val_auc"])
        final_epoch = int(df["epoch"].iloc[-1])
        final_val = float(df["val_auc"].iloc[-1])
        final_train = float(df["train_auc"].iloc[-1])
        rows.append({
            "arm": arm, unit_name: unit, "fold": fold_dir,
            "n_epochs": final_epoch + 1,
            "peak_epoch": peak_epoch,
            "peak_val_auc": peak_val,
            "final_val_auc": final_val,
            "final_train_auc": final_train,
            "decay_from_peak": peak_val - final_val,
            "peak_frac": peak_epoch / max(final_epoch, 1),
        })
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, label: str) -> None:
    print(f"\n=== {label}: {len(df)} runs ===")
    print(f"Median peak epoch as fraction of total: {df['peak_frac'].median():.3f}")
    print(f"Runs peaking in first half of training: {(df['peak_frac'] <= 0.5).mean()*100:.1f}%")
    print(f"Mean decay from peak to final val_auc: {df['decay_from_peak'].mean():.4f}")
    print(f"Median decay from peak to final val_auc: {df['decay_from_peak'].median():.4f}")
    print(f"Runs with decay > 0.02 AUC: {(df['decay_from_peak'] > 0.02).mean()*100:.1f}%")
    print(f"Mean final_train_auc: {df['final_train_auc'].mean():.4f}  (near 1.0 = memorized training set)")
    print("\nBy arm:")
    print(df.groupby("arm")[["peak_frac", "decay_from_peak", "final_train_auc"]].mean().sort_values("decay_from_peak", ascending=False).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[3])
    args = parser.parse_args()

    bigtb_root = args.repo_root / "runs_fixed_epoch" / "bigtb_full_comparison"
    d1_root = args.repo_root / "runs_fixed_epoch" / "proteingym_d1_full_comparison"
    out_dir = args.repo_root / "diagnostic" / "00_statistical_tests" / "results" / "fixed_epoch_convergence_check"
    out_dir.mkdir(parents=True, exist_ok=True)

    bigtb_df = scan(bigtb_root, "drug")
    bigtb_df.to_csv(out_dir / "bigtb_convergence.csv", index=False)
    summarize(bigtb_df, "BigTB")

    d1_df = scan(d1_root, "protein_id")
    d1_df.to_csv(out_dir / "d1_convergence.csv", index=False)
    summarize(d1_df, "ProteinGym D1")


if __name__ == "__main__":
    main()
