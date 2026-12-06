#!/usr/bin/env python3
"""Build LLR-based retention pools, replacing PPPL's norm_score policies.

mut1_top50 (LLR): keep the 50% of augmented rows with the HIGHEST llr_mean
    (most favorable relative to wildtype) -- same rank-based, calibration-free
    logic as the PPPL version, just ranked on LLR instead of norm_score.

mut1_llr0 (replaces mut1_0p01): keep rows with llr_mean >= 0 -- a natural,
    dimensionless threshold ("the model doesn't think this mutation is less
    likely than the wildtype residue"), replacing the arbitrary 1%-of-PPPL
    cutoff that had no equivalent natural interpretation under LLR's scale.

Also rebuilds the matched-count random-retention control at the LLR-top50
count, for the same random-vs-filtered comparison as before.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = REPO_ROOT / "datasets" / "augmented_1_llr"
DRUGS = [
    "ethambutol", "ethionamide", "isoniazid", "levofloxacin",
    "moxifloxacin", "pyrazinamide", "rifampicin", "streptomycin",
]


def build_top50(df: pd.DataFrame) -> pd.DataFrame:
    df_wt = df[df["aug_mutations"] == 0].copy()
    df_aug = df[df["aug_mutations"] > 0].dropna(subset=["llr_mean"]).copy()
    n_keep = max(int(len(df_aug) * 0.5), 1) if len(df_aug) else 0
    df_keep = df_aug.nlargest(n_keep, "llr_mean")  # highest LLR = most favorable
    return pd.concat([df_wt, df_keep], ignore_index=True)


def build_llr0(df: pd.DataFrame) -> pd.DataFrame:
    df_wt = df[df["aug_mutations"] == 0].copy()
    df_aug = df[df["aug_mutations"] > 0].dropna(subset=["llr_mean"]).copy()
    df_keep = df_aug[df_aug["llr_mean"] >= 0.0]
    return pd.concat([df_wt, df_keep], ignore_index=True)


def build_random_matched(df: pd.DataFrame, n_keep: int, seed: int) -> pd.DataFrame:
    df_wt = df[df["aug_mutations"] == 0].copy()
    df_aug = df[df["aug_mutations"] > 0].dropna(subset=["llr_mean"]).copy()
    n_keep = min(n_keep, len(df_aug))
    df_keep = df_aug.sample(n=n_keep, random_state=seed)
    return pd.concat([df_wt, df_keep], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--top50-out", type=Path, default=REPO_ROOT / "datasets" / "augmented_1_llr_top50")
    parser.add_argument("--llr0-out", type=Path, default=REPO_ROOT / "datasets" / "augmented_1_llr0")
    parser.add_argument("--random50-out", type=Path, default=REPO_ROOT / "datasets" / "augmented_1_llr_random50")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    for d in [args.top50_out, args.llr0_out, args.random50_out]:
        d.mkdir(parents=True, exist_ok=True)

    for drug in DRUGS:
        df = pd.read_csv(args.input_dir / f"{drug}_augmented.csv")

        top50 = build_top50(df)
        top50.to_csv(args.top50_out / f"{drug}_augmented.csv", index=False)
        n_top50_aug = int((top50["aug_mutations"] > 0).sum())

        llr0 = build_llr0(df)
        llr0.to_csv(args.llr0_out / f"{drug}_augmented.csv", index=False)
        n_llr0_aug = int((llr0["aug_mutations"] > 0).sum())

        random50 = build_random_matched(df, n_keep=n_top50_aug, seed=args.seed)
        random50.to_csv(args.random50_out / f"{drug}_augmented.csv", index=False)
        n_random50_aug = int((random50["aug_mutations"] > 0).sum())

        print(f"[{drug}] top50_kept={n_top50_aug} llr0_kept={n_llr0_aug} random50_matched={n_random50_aug}")

    print(f"[INFO] Wrote {args.top50_out}, {args.llr0_out}, {args.random50_out}")


if __name__ == "__main__":
    main()
