#!/usr/bin/env python3
"""Random-retention control: matched-count control for mut1_top50.

mut1_top50 keeps the n_keep augmented rows with the lowest norm_score (most
ESM-plausible). This keeps the SAME n_keep count per drug, but selected
uniformly at random instead of by ESM rank. Comparing single_mut/mut1_top50
against this arm answers whether ESM-based filtering itself adds value beyond
just having fewer/matched-count augmented examples -- without it, "PLM
filtering is best" and "any matched-size random subset does about as well"
are not distinguishable.

Mirrors generate_top_percent_datasets.py's selection logic exactly except for
nsmallest(norm_score) -> random sample, so counts match mut1_top50 row-for-row.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = REPO_ROOT / "datasets" / "augmented_1"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "datasets" / "augmented_1_random50"


def find_augmented_files(input_dir: Path) -> List[Tuple[str, Path]]:
    files = []
    for path in sorted(input_dir.glob("*_augmented.csv")):
        drug = path.name.replace("_augmented.csv", "")
        files.append((drug, path))
    return files


def compute_norm_scores(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    wt_df = df[df["aug_mutations"] == 0]
    if wt_df.empty:
        raise ValueError("No WT rows found (aug_mutations==0).")
    wt_map = dict(zip(wt_df["Filename"], wt_df["PPPL_mean"]))
    df["PPPL_ref"] = df["Filename"].map(wt_map)
    df["PPPL_ref"] = df["PPPL_ref"].replace(0.0, np.nan)
    df["norm_score"] = df["score"] / df["PPPL_ref"]
    return df


def select_random_matched(df: pd.DataFrame, retention_rate: float, seed: int) -> pd.DataFrame:
    """Keep a random subset of augmented rows, matched in count to top-N% retention."""
    df_wt = df[df["aug_mutations"] == 0].copy()
    df_aug = df[df["aug_mutations"] > 0].copy()
    df_aug_valid = df_aug.dropna(subset=["norm_score"]).copy()

    n_aug_valid = len(df_aug_valid)
    if n_aug_valid == 0:
        return pd.concat([df_wt, df_aug_valid], ignore_index=True)

    n_keep = int(np.floor(n_aug_valid * retention_rate))
    if retention_rate > 0 and n_keep == 0:
        n_keep = 1

    df_aug_keep = df_aug_valid.sample(n=n_keep, random_state=seed).copy()
    return pd.concat([df_wt, df_aug_keep], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--retention-rate", type=float, default=0.5, help="Fraction or percent, matched to mut1_top50 (default 0.5)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    retention_rate = args.retention_rate if args.retention_rate <= 1.0 else args.retention_rate / 100.0
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for drug, path in find_augmented_files(args.input_dir):
        df = pd.read_csv(path)
        df = compute_norm_scores(df)
        df_filtered = select_random_matched(df, retention_rate, seed=args.seed)

        out_path = args.output_dir / f"{drug}_augmented.csv"
        df_filtered.to_csv(out_path, index=False)

        n_aug = int((df_filtered["aug_mutations"] > 0).sum())
        summary.append({"drug": drug, "total_rows": len(df_filtered), "aug_rows_kept": n_aug})
        print(f"[{drug}] kept {n_aug} random augmented rows -> {out_path}")

    summary_df = pd.DataFrame(summary).sort_values("drug")
    summary_csv = args.output_dir / "random_retention_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(f"[INFO] Summary: {summary_csv}")


if __name__ == "__main__":
    main()
